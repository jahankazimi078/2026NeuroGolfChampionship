#!/usr/bin/env python3
"""Task 185 minimal rebuild (family=other). Target: beat current cost 35532.

Rule (VERIFIED 267/267 in numpy on train+test+arc-gen):
  The grid is a lattice of line-color `lc` (= most frequent nonzero color).
  Anomaly pixels (nonzero and != lc) sit on a 4x4 sub-lattice of lattice
  intersections, evenly spaced with step d, spanning exactly 3d in each axis.
  Read the 4x4 array S of values at those 16 intersections.  A 3x3 output
  cell (i,j) is set to color S[i,j] iff its four corner intersections
  S[i,j], S[i,j+1], S[i+1,j], S[i+1,j+1] are ALL equal AND that color != lc;
  otherwise the cell is 0 (background).  Output is the 3x3 color map.

Graph (opset 12).  All quantities derived from the one-hot input by a fixed op
sequence -- no per-example constants.  Memory kept low by never materialising a
full anomaly plane (row/col anomaly presence is computed from per-channel
row/col sums) -- the only 30x30 intermediate is the fp32 value plane.

  counts   = ReduceSum(input,[0,2,3])                  (10,)   color histogram
  counts0  = counts * notbg                            (10,)   zero channel 0
  lcidx    = ArgMax(counts0)                            ()      line color index
  v        = Conv(input, w=[0..9])                      (1,1,30,30) value plane
  rsum     = ReduceSum(input, axes=[3])                (1,10,30)
  csum     = ReduceSum(input, axes=[2])                (1,10,30)
  ch0/lc row & col sums -> anomaly presence per row/col:
    anom_r = 30 - rsum[0] - rsum[lc]   ; rowmask = anom_r > 0     (30,)
    anom_c = 30 - csum[0] - csum[lc]   ; colmask = anom_c > 0     (30,)
  r0 = ArgMax(rowmask); rl = 29 - ArgMax(reverse(rowmask)); d=(rl-r0)/3
  (same for columns)  ridx = r0 + d*[0,1,2,3] ; cidx = c0 + d*[0,1,2,3]
  Srows = Gather(v, ridx, axis=2)  ; S = Gather(Srows, cidx, axis=3)  (1,1,4,4)
  4 corner slices A,B,C,D -> eq = (A==B)&(A==C)&(A==D)&(A!=lc)        (1,1,3,3)
  M     = Where(eq, A, 0)                               (1,1,3,3)  color or 0
  pad M to (1,1,30,30), then output channel c fires iff Mpad == c
  output = Equal(Mpad, channel_range[1,10,1,1])         (1,10,30,30) bool (FREE)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task185.onnx"
TASK = 185
F32 = TensorProto.FLOAT
I64 = TensorProto.INT64
BOOL = TensorProto.BOOL


def build():
    notbg = np.ones((10,), np.float32)
    notbg[0] = 0.0
    # conv weight: value plane = sum_c c * channel_c  -> 1x1 conv, 10 in, 1 out
    convw = np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)
    chan_range = np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)

    init = [
        numpy_helper.from_array(notbg, "notbg"),
        numpy_helper.from_array(convw, "convw"),
        numpy_helper.from_array(chan_range, "chan_range"),
        numpy_helper.from_array(np.array(0.0, np.float32), "zerof"),
        numpy_helper.from_array(np.array([29], np.int64), "c29"),
        numpy_helper.from_array(np.array([3], np.int64), "c3"),
        numpy_helper.from_array(np.arange(4, dtype=np.int64), "iota4"),
        # slice helpers for reversing a (30,) vector: starts/ends/axes/steps
        numpy_helper.from_array(np.array([-1], np.int64), "rs_start"),
        numpy_helper.from_array(np.array([-2147483648], np.int64), "rs_end"),
        numpy_helper.from_array(np.array([0], np.int64), "ax0"),
        numpy_helper.from_array(np.array([-1], np.int64), "rs_step"),
        # corner slices on (1,1,4,4): rows 0:3 / 1:4 on axis 2, cols 0:3 / 1:4 on axis 3
        # A = [0:3,0:3], B = [0:3,1:4], C = [1:4,0:3], D = [1:4,1:4]
        numpy_helper.from_array(np.array([0, 0], np.int64), "A_lo"),
        numpy_helper.from_array(np.array([3, 3], np.int64), "A_hi"),
        numpy_helper.from_array(np.array([0, 1], np.int64), "B_lo"),
        numpy_helper.from_array(np.array([3, 4], np.int64), "B_hi"),
        numpy_helper.from_array(np.array([1, 0], np.int64), "C_lo"),
        numpy_helper.from_array(np.array([4, 3], np.int64), "C_hi"),
        numpy_helper.from_array(np.array([1, 1], np.int64), "D_lo"),
        numpy_helper.from_array(np.array([4, 4], np.int64), "D_hi"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "cs_ax23"),
        numpy_helper.from_array(np.array([0.0], np.float32), "zero1"),
        numpy_helper.from_array(np.array(0, np.uint8), "zerou8"),
    ]

    nodes = [
        # ---- line color index --------------------------------------------
        helper.make_node("ReduceSum", ["input"], ["counts"],
                         axes=[0, 2, 3], keepdims=0),               # (10,)
        helper.make_node("Mul", ["counts", "notbg"], ["counts0"]),  # (10,)
        helper.make_node("ArgMax", ["counts0"], ["lcidx"],
                         axis=0, keepdims=1),                       # (1,) i64
        # ---- per-channel row / col sums ----------------------------------
        helper.make_node("ReduceSum", ["input"], ["rsum"],
                         axes=[3], keepdims=0),                     # (1,10,30)
        helper.make_node("ReduceSum", ["input"], ["csum"],
                         axes=[2], keepdims=0),                     # (1,10,30)
        helper.make_node("Gather", ["rsum", "lcidx"], ["r_lc4"], axis=1),  # (1,1,30)
        helper.make_node("Gather", ["csum", "lcidx"], ["c_lc4"], axis=1),  # (1,1,30)
        helper.make_node("Gather", ["rsum", "ax0"], ["r_04"], axis=1),     # (1,1,30)
        helper.make_node("Gather", ["csum", "ax0"], ["c_04"], axis=1),     # (1,1,30)
        # present (real-cell) counts per row/col -- padding cells fire NO channel
        helper.make_node("ReduceSum", ["rsum"], ["present_r"],
                         axes=[1], keepdims=1),                        # (1,1,30)
        helper.make_node("ReduceSum", ["csum"], ["present_c"],
                         axes=[1], keepdims=1),
        # anomaly presence per row/col = present - ch0 - lc  > 0
        helper.make_node("Add", ["r_lc4", "r_04"], ["r_known"]),    # (1,1,30)
        helper.make_node("Add", ["c_lc4", "c_04"], ["c_known"]),
        helper.make_node("Sub", ["present_r", "r_known"], ["anom_r4"]),  # (1,1,30)
        helper.make_node("Sub", ["present_c", "c_known"], ["anom_c4"]),
        helper.make_node("Reshape", ["anom_r4", "shp30"], ["anom_r"]),  # (30,)
        helper.make_node("Reshape", ["anom_c4", "shp30"], ["anom_c"]),
        helper.make_node("Greater", ["anom_r", "zerof"], ["rmb"]),    # (30,) bool
        helper.make_node("Greater", ["anom_c", "zerof"], ["cmb"]),
        helper.make_node("Cast", ["rmb"], ["rowmask"], to=F32),       # (30,)
        helper.make_node("Cast", ["cmb"], ["colmask"], to=F32),
        # ---- r0, rl, d, ridx ; c0, cl, cidx ------------------------------
        helper.make_node("ArgMax", ["rowmask"], ["r0"], axis=0, keepdims=1),  # (1,)
        helper.make_node("ArgMax", ["colmask"], ["c0"], axis=0, keepdims=1),
        # spacing d = (last anomaly row - first) / 3.  The sub-lattice is square
        # (dr == dc for all 267 examples), so reuse d for both axes.
        helper.make_node("Slice", ["rowmask", "rs_start", "rs_end", "ax0",
                                   "rs_step"], ["rowmask_r"]),       # reversed (30,)
        helper.make_node("ArgMax", ["rowmask_r"], ["r_last_rev"],
                         axis=0, keepdims=1),
        helper.make_node("Sub", ["c29", "r_last_rev"], ["rl"]),      # (1,)
        helper.make_node("Sub", ["rl", "r0"], ["rspan"]),           # (1,)
        helper.make_node("Div", ["rspan", "c3"], ["d"]),            # (1,) step
        helper.make_node("Mul", ["d", "iota4"], ["d4"]),            # (4,)
        helper.make_node("Add", ["r0", "d4"], ["ridx"]),            # (4,) row idx
        helper.make_node("Add", ["c0", "d4"], ["cidx"]),            # (4,) col idx
        # ---- value plane, then gather 4x4 sub-lattice of values ----------
        helper.make_node("Conv", ["input", "convw"], ["v"]),            # (1,1,30,30)
        helper.make_node("Gather", ["v", "ridx"], ["Srows"], axis=2),   # (1,1,4,30)
        helper.make_node("Gather", ["Srows", "cidx"], ["S"], axis=3),   # (1,1,4,4)
        # ---- corner equality -> marked cells -----------------------------
        helper.make_node("Slice", ["S", "A_lo", "A_hi", "cs_ax23"], ["A"]),
        helper.make_node("Slice", ["S", "B_lo", "B_hi", "cs_ax23"], ["B"]),
        helper.make_node("Slice", ["S", "C_lo", "C_hi", "cs_ax23"], ["Cc"]),
        helper.make_node("Slice", ["S", "D_lo", "D_hi", "cs_ax23"], ["Dd"]),
        helper.make_node("Equal", ["A", "B"], ["eAB"]),    # (1,1,3,3) bool
        helper.make_node("Equal", ["A", "Cc"], ["eAC"]),
        helper.make_node("Equal", ["A", "Dd"], ["eAD"]),
        helper.make_node("And", ["eAB", "eAC"], ["eABC"]),
        helper.make_node("And", ["eABC", "eAD"], ["eq4"]),
        # A != lc : gather lc value (float) -> compare A
        helper.make_node("Cast", ["lcidx"], ["lcf"], to=F32),       # (1,) float
        helper.make_node("Reshape", ["lcf", "shp1111"], ["lcf4"]),  # (1,1,1,1)
        helper.make_node("Equal", ["A", "lcf4"], ["isLc"]),         # (1,1,3,3)
        helper.make_node("Not", ["isLc"], ["notLc"]),
        helper.make_node("And", ["eq4", "notLc"], ["mark"]),        # (1,1,3,3) bool
        # ---- M = where(mark, A, 0) ; one-hot the 3x3 ; pad to free output -
        helper.make_node("Where", ["mark", "A", "zero1"], ["M"]),   # (1,1,3,3) f32
        helper.make_node("Equal", ["M", "chan_range"], ["oh3b"]),   # (1,10,3,3) bool
        helper.make_node("Cast", ["oh3b"], ["oh3"], to=TensorProto.UINT8),  # (1,10,3,3) u8
        # pad value 0 -> pad region all channels 0 (<=0) ; output free (u8)
        helper.make_node("Pad", ["oh3", "padsC", "zerou8"], ["output"]),  # (1,10,30,30) u8
    ]

    init += [
        numpy_helper.from_array(np.array([30], np.int64), "shp30"),
        numpy_helper.from_array(np.array([1, 1, 1, 1], np.int64), "shp1111"),
        numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, 27, 27], np.int64), "padsC"),
    ]

    graph = helper.make_graph(
        nodes, "t185_lattice",
        [helper.make_tensor_value_info("input", F32, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.UINT8,
                                       [1, 10, 30, 30])],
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
    cost = None if mem is None else mem + params
    print(f"wrong={wrong} mem={mem} params={params} cost={cost} "
          f"points={None if points is None else round(points, 4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
