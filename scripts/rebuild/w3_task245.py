#!/usr/bin/env python3
"""Task 245 minimal rebuild: translate the 2-shape to the marker-rectangle center.

Rule (verified 267/267 in numpy): the grid (7..10 square-ish) holds four 3s at
the corners of a rectangle plus one connected 2-shape. Output = same 3s, with the
2-shape translated by an integer vector so its bounding-box center coincides with
the center of the 3-corner rectangle. Colors are always {0,2,3}.

Geometry exploited:
  - Reduce the 2- and 3-masks to row/column profiles (which rows/cols contain the
    color). The 3-profile has exactly two 1s (the rectangle's two distinct
    rows/cols), so summing the index over it gives r3min+r3max directly; no min/max
    needed for the 3s.
  - 2*dr = (r3min+r3max) - (r2min+r2max) is an exact integer, so the row-shift
    permutation is Equal(2*(i-j), 2*dr) with a constant 2*(i-j) matrix; no division,
    no float rounding. Same for columns.
  - shifted = Prow @ m2 @ Pcol (two MatMuls). Shifted 2s and the 3s always land
    inside the real grid, so the present-cell mask cleanly sentinels pad cells.

All per-cell tensors live in a 10x10 fp16 plane; the index reductions collapse to
tiny (10,1)/(1,10) profile vectors, so memory is dominated only by the few 10x10
masks and the final 30x30 uint8 pad buffer.

Graph (opset 12, ir_version 8):
  m2,m3,m0 = Slice(input ch2/ch3/ch0, 0:10,0:10) -> Cast f16   (1,1,10,10)
  m2r=ReduceMax(m2,ax3) ; m2c=ReduceMax(m2,ax2) ; m3r,m3c likewise   profiles
  R3 = ReduceSum(idx*m3r) = r3min+r3max ; C3 likewise
  r2mx=ReduceMax(idx*m2r) ; r2mn=ReduceMin(Where(m2r,idx,BIG)) ; cols likewise
  d2r = R3 - r2mn - r2mx ; d2c = C3 - c2mn - c2mx                (= 2*dr, 2*dc)
  Prow=Equal(IJ2,d2r)->f16 ; Pcol=Equal(JI2,d2c)->f16
  shft = MatMul(MatMul(Prow,m2),Pcol)
  val  = 3*m3 + 2*shft -> Cast u8
  pres = m0+m2+m3 ; vals = Where(pres==0, 255, val)
  vp = Pad(vals,255) ; out = Equal(vp,[0..9]) -> bool            (FREE output)
"""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = str(__import__('pathlib').Path(__file__).resolve().parents[2])
OUT = f"{ROOT}/data/processed/rebuild_w3/task245.onnx"
TASK = 245
N = 10
BIG = 99.0


def build():
    ri = np.arange(N)
    IJ2 = (2 * (ri.reshape(N, 1) - ri.reshape(1, N))).astype(np.float16)
    JI2 = (2 * (ri.reshape(1, N) - ri.reshape(N, 1))).astype(np.float16)
    ridx_r = ri.reshape(1, 1, N, 1).astype(np.float16)  # row index column
    ridx_c = ri.reshape(1, 1, 1, N).astype(np.float16)  # col index row

    init = [
        numpy_helper.from_array(np.array([0, 0, 0], np.int64), "s000"),
        numpy_helper.from_array(np.array([1, 10, 10], np.int64), "e0_10_10"),
        numpy_helper.from_array(np.array([2, 0, 0], np.int64), "s200"),
        numpy_helper.from_array(np.array([3, 10, 10], np.int64), "e3_10_10"),
        numpy_helper.from_array(np.array([3, 0, 0], np.int64), "s300"),
        numpy_helper.from_array(np.array([4, 10, 10], np.int64), "e4_10_10"),
        numpy_helper.from_array(np.array([1, 2, 3], np.int64), "ax123"),
        numpy_helper.from_array(np.array(2, np.float16), "two"),
        numpy_helper.from_array(np.array(3, np.float16), "three"),
        numpy_helper.from_array(np.array(0, np.float16), "zero"),
        numpy_helper.from_array(np.array(BIG, np.float16), "big"),
        numpy_helper.from_array(ridx_r, "ridx_r"),
        numpy_helper.from_array(ridx_c, "ridx_c"),
        numpy_helper.from_array(IJ2, "IJ2"),
        numpy_helper.from_array(JI2, "JI2"),
        numpy_helper.from_array(np.array(255, np.uint8), "sent"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 20, 20], np.int64), "pads"),
        numpy_helper.from_array(
            np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), "rng"),
    ]

    nodes = [
        # channel slices cropped to 10x10, in fp16
        helper.make_node("Slice", ["input", "s200", "e3_10_10", "ax123"],
                         ["m2_32"]),
        helper.make_node("Cast", ["m2_32"], ["m2"], to=TensorProto.FLOAT16),
        helper.make_node("Slice", ["input", "s300", "e4_10_10", "ax123"],
                         ["m3_32"]),
        helper.make_node("Cast", ["m3_32"], ["m3"], to=TensorProto.FLOAT16),
        helper.make_node("Slice", ["input", "s000", "e0_10_10", "ax123"],
                         ["m0_32"]),
        helper.make_node("Cast", ["m0_32"], ["m0"], to=TensorProto.FLOAT16),
        # row/column presence profiles
        helper.make_node("ReduceMax", ["m2"], ["m2r"], axes=[3], keepdims=1),
        helper.make_node("ReduceMax", ["m2"], ["m2c"], axes=[2], keepdims=1),
        helper.make_node("ReduceMax", ["m3"], ["m3r"], axes=[3], keepdims=1),
        helper.make_node("ReduceMax", ["m3"], ["m3c"], axes=[2], keepdims=1),
        # 3-rectangle: r3min+r3max, c3min+c3max  (profiles have exactly 2 ones)
        helper.make_node("Mul", ["ridx_r", "m3r"], ["r3w"]),
        helper.make_node("ReduceSum", ["r3w"], ["R3"], axes=[2, 3], keepdims=1),
        helper.make_node("Mul", ["ridx_c", "m3c"], ["c3w"]),
        helper.make_node("ReduceSum", ["c3w"], ["C3"], axes=[2, 3], keepdims=1),
        # 2-shape bbox extremes from profiles
        helper.make_node("Mul", ["ridx_r", "m2r"], ["r2w"]),
        helper.make_node("ReduceMax", ["r2w"], ["r2mx"], axes=[2, 3],
                         keepdims=1),
        helper.make_node("Mul", ["ridx_c", "m2c"], ["c2w"]),
        helper.make_node("ReduceMax", ["c2w"], ["c2mx"], axes=[2, 3],
                         keepdims=1),
        helper.make_node("Cast", ["m2r"], ["m2rb"], to=TensorProto.BOOL),
        helper.make_node("Where", ["m2rb", "ridx_r", "big"], ["r2masked"]),
        helper.make_node("ReduceMin", ["r2masked"], ["r2mn"], axes=[2, 3],
                         keepdims=1),
        helper.make_node("Cast", ["m2c"], ["m2cb"], to=TensorProto.BOOL),
        helper.make_node("Where", ["m2cb", "ridx_c", "big"], ["c2masked"]),
        helper.make_node("ReduceMin", ["c2masked"], ["c2mn"], axes=[2, 3],
                         keepdims=1),
        # 2*dr = R3 - r2mn - r2mx ; 2*dc = C3 - c2mn - c2mx
        helper.make_node("Sub", ["R3", "r2mn"], ["t_r"]),
        helper.make_node("Sub", ["t_r", "r2mx"], ["d2r"]),
        helper.make_node("Sub", ["C3", "c2mn"], ["t_c"]),
        helper.make_node("Sub", ["t_c", "c2mx"], ["d2c"]),
        # permutation matrices
        helper.make_node("Equal", ["IJ2", "d2r"], ["Prowb"]),
        helper.make_node("Cast", ["Prowb"], ["Prow"], to=TensorProto.FLOAT16),
        helper.make_node("Equal", ["JI2", "d2c"], ["Pcolb"]),
        helper.make_node("Cast", ["Pcolb"], ["Pcol"], to=TensorProto.FLOAT16),
        # shifted 2-mask = Prow @ m2 @ Pcol
        helper.make_node("MatMul", ["Prow", "m2"], ["pm"]),
        helper.make_node("MatMul", ["pm", "Pcol"], ["shft"]),
        # value plane -> sentinel pad -> one-hot decode
        helper.make_node("Mul", ["m3", "three"], ["v3"]),
        helper.make_node("Mul", ["shft", "two"], ["v2"]),
        helper.make_node("Add", ["v3", "v2"], ["val"]),
        helper.make_node("Cast", ["val"], ["valu"], to=TensorProto.UINT8),
        helper.make_node("Add", ["m0", "m2"], ["p02"]),
        helper.make_node("Add", ["p02", "m3"], ["pres"]),
        helper.make_node("Equal", ["pres", "zero"], ["padb"]),
        helper.make_node("Where", ["padb", "sent", "valu"], ["vals"]),
        helper.make_node("Pad", ["vals", "pads", "sent"], ["vp"]),
        helper.make_node("Equal", ["vp", "rng"], ["output"]),
    ]

    graph = helper.make_graph(
        nodes, "t245_center_shift",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL,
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
    print(f"wrong={wrong} mem={mem} params={params} "
          f"cost={None if mem is None else mem + params} "
          f"points={None if points is None else round(points, 4)}")
    return wrong, mem, params, points


if __name__ == "__main__":
    build()
    verify()
